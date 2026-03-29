#include <array>
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <random>
#include <map>
#include <unordered_map>
#include <sstream>
#include <fstream>
#include <format>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <raylib.h>

#include <cuda_runtime.h>
#include <curand_kernel.h>

// Proportional: 30k
// Elitism: 400k

constexpr int POPULATION_SIZE = 512000;
constexpr int GENERATIONS_COUNT = 100;
constexpr int WINDOW_WIDTH = 1400;
constexpr int WINDOW_HEIGHT = 900;
constexpr float MUTATION_RATE = 0.7;
constexpr int CROSSOVER_RATE = 80;
constexpr int MAX_SEQUENCE_LENGTH = 64;
constexpr int THREADS_PER_BLOCK = 1024;
constexpr float ELITE_RATE = 0.02;
constexpr int TOURNAMENT_SIZE = 3;

const int NUM_RUNS = 10;

constexpr const char* SEQ8  = "10110001";
constexpr const char* SEQ20 = "10100110100101100101"; // SEQ20 → 9
constexpr const char* SEQ24 = "110010010010010010010011"; // SEQ24 → 9
constexpr const char* SEQ25 = "0010011000011000011000011"; // SEQ25 → 8
constexpr const char* SEQ36 = "000110011000001111111001100001100100"; // SEQ36 → 14
constexpr const char* SEQ48 = "001001100110000011111111110000001100110010011111"; // SEQ48 → 22
constexpr const char* SEQ50 = "11010101011110100010001000010001000101111010101011"; // SEQ50 → 21
constexpr const char* SEQ60 = "001110111111110001111111111010001111111111110000111111011010"; // SEQ60 → 34
constexpr const char* SEQ64 = "1111111111110101001100110010011001100100110011001010111111111111"; // SEQ64 → 42

const char* g_currentSequence = SEQ64;
int g_sequenceLength;
std::string g_timestamp;

static int g_current_run = 0;

enum SelectionStrategy { FITNESS_PROPORTIONAL, TOURNAMENT, ELITISM};

const SelectionStrategy g_currentSelectionStrategy = SelectionStrategy::ELITISM;

enum Fold { FWD, LEFT, RIGHT, FOLD_COUNT };

enum ProteinType { HYDROPHOBIC = 1, HYDROPHILIC = 0 };

const std::string getCurrentStrategyName() {
    if (g_currentSelectionStrategy == SelectionStrategy::FITNESS_PROPORTIONAL) return "f-proportional";
    if (g_currentSelectionStrategy == SelectionStrategy::ELITISM) return "elitism";
    if (g_currentSelectionStrategy == SelectionStrategy::TOURNAMENT) return "tournament";
}

const char* getCurrentSequeneceName() {
    if (g_currentSequence == SEQ8)  return "SEQ8";
    if (g_currentSequence == SEQ20) return "SEQ20";
    if (g_currentSequence == SEQ24) return "SEQ24";
    if (g_currentSequence == SEQ25) return "SEQ25";
    if (g_currentSequence == SEQ36) return "SEQ36";
    if (g_currentSequence == SEQ48) return "SEQ48";
    if (g_currentSequence == SEQ50) return "SEQ50";
    if (g_currentSequence == SEQ60) return "SEQ60";
    if (g_currentSequence == SEQ64) return "SEQ64";
    return "UNKNOWN";
}

int getCurrentSequenceOptimalValue() {
    if (g_currentSequence == SEQ8)  return 8;
    if (g_currentSequence == SEQ20) return 9;
    if (g_currentSequence == SEQ24) return 9;
    if (g_currentSequence == SEQ25) return 8;
    if (g_currentSequence == SEQ36) return 14;
    if (g_currentSequence == SEQ48) return 22;
    if (g_currentSequence == SEQ50) return 21;
    if (g_currentSequence == SEQ60) return 34;
    if (g_currentSequence == SEQ64) return 42;
    return -1;
}

struct Coordinate {
    int x, y;
    __host__ __device__ Coordinate() : x(0), y(0) {}
    __host__ __device__ Coordinate(int x, int y) : x(x), y(y) {}
};

struct FitnessResult {
    double fitness;
    int hydrophobic;
    int overlaps;
    __host__ __device__ FitnessResult() : fitness(0.0), hydrophobic(0), overlaps(0) {}
    __host__ __device__ FitnessResult(double f, int h, int o) : fitness(f), hydrophobic(h), overlaps(o) {}
};

__device__ bool areAdjacent(const Coordinate& a, const Coordinate& b) {
    int dx = abs(a.x - b.x);
    int dy = abs(a.y - b.y);
    return (dx + dy) == 1;
}

__device__ void generateCoordinates(const Fold* sequence, int sequenceLength, Coordinate* coordinates) {
    coordinates[0] = Coordinate(0, 0);
    if (sequenceLength > 1) {
        coordinates[1] = Coordinate(0, 1); // starting step "up"
    }

    int dx = 0, dy = 1; // start facing UP

    for (int i = 0; i < sequenceLength - 2; ++i) {
        int coordIndex = i + 2;
        if (coordIndex >= sequenceLength) break;

        Fold fold = sequence[i];
        if (fold == LEFT) {
            // rotate left: (dx, dy) -> (-dy, dx)
            int tmp = dx;
            dx = -dy;
            dy = tmp;
        } else if (fold == RIGHT) {
            // rotate right: (dx, dy) -> (dy, -dx)
            int tmp = dx;
            dx = dy;
            dy = -tmp;
        }
        // FWD keeps (dx, dy) unchanged

        Coordinate& prev = coordinates[coordIndex - 1];
        coordinates[coordIndex] = Coordinate(prev.x + dx, prev.y + dy);
    }
}

__device__ int countOverlapping(const Coordinate* coordinates, int length) {
    int count = 0;
    for (int i = 0; i < length; ++i) {
        for (int j = i + 1; j < length; ++j) {
            if (coordinates[i].x == coordinates[j].x && coordinates[i].y == coordinates[j].y) {
                count++;
            }
        }
    }
    return count;
}

__device__ int countHydrophobicNeighbours(const Coordinate* coordinates, const char* sequence, int length) {
    int count = 0;
    for (int i = 0; i < length; ++i) {
        if (sequence[i] == '0') continue;

        for (int j = i + 2; j < length; ++j) {
            if (sequence[j] == '0') continue;

            if (areAdjacent(coordinates[i], coordinates[j])) {
                count++;
            }
        }
    }
    return count;
}

__global__ void evaluateFitnessKernel(
    const Fold* d_population,
    const char* d_sequence,
    FitnessResult* d_results,
    int populationSize,
    int sequenceLength
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= populationSize) return;

    Coordinate coordinates[MAX_SEQUENCE_LENGTH];

    const Fold* individual = &d_population[idx * (sequenceLength - 2)];

    generateCoordinates(individual, sequenceLength, coordinates);

    int overlapping = countOverlapping(coordinates, sequenceLength);
    int hydrophobic = countHydrophobicNeighbours(coordinates, d_sequence, sequenceLength);

    double fitness = (double) hydrophobic / pow((double)(overlapping + 1), 2.0);

    d_results[idx] = FitnessResult(fitness, hydrophobic, overlapping);
}

__global__ void mutationKernel(
    Fold* d_population,
    int populationSize,
    int sequenceLength,
    float mutationRate,
    unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalElements = populationSize * (sequenceLength - 2);
    
    __shared__ curandState sharedStates[32];
    
    if (threadIdx.x < 32) {
        curand_init(seed, blockIdx.x * 32 + threadIdx.x, 0, &sharedStates[threadIdx.x]);
    }
    __syncthreads();
    
    if (idx >= totalElements) return;
    
    int sharedIdx = threadIdx.x % 32;
    
    if (curand_uniform(&sharedStates[sharedIdx]) < mutationRate / 100.0) {
        d_population[idx] = static_cast<Fold>(curand(&sharedStates[sharedIdx]) % FOLD_COUNT);
    }
}

__global__ void initCurandKernel(curandState* states, unsigned long seed, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}

__global__ void crossoverKernel(
    const Fold* d_population,
    Fold* d_offspring,
    int populationSize,
    int sequenceLength,
    float crossoverRate,
    unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= populationSize / 2) return;

    __shared__ curandState sharedStates[32];
    
    if (threadIdx.x < 32) {
        curand_init(seed, blockIdx.x * 32 + threadIdx.x, 0, &sharedStates[threadIdx.x]);
    }
    __syncthreads();
    
    int sharedIdx = threadIdx.x % 32;
    int foldLength = sequenceLength - 2;

    const Fold* parentA = &d_population[idx * foldLength];
    Fold* child = &d_offspring[idx * foldLength];
    
    for (int i = 0; i < foldLength; i++) {
        child[i] = parentA[i];
    }

    if (curand_uniform(&sharedStates[sharedIdx]) < crossoverRate / 100.0f) {
        int partnerIdx = curand(&sharedStates[sharedIdx]) % populationSize;
        const Fold* parentB = &d_population[partnerIdx * foldLength];
        int crossoverPoint = (curand(&sharedStates[sharedIdx]) % (foldLength - 1)) + 1;

        for (int i = crossoverPoint; i < foldLength; i++) {
            child[i] = parentB[i];
        }
    }
}

struct Random {
    Random(const Random&) = delete;
    Random& operator=(const Random&) = delete;

    static Random& getInstance() {
        static Random instance;
        return instance;
    }

    static std::mt19937& getRNG() {
        return getInstance().mt;
    }

    int getRandomInt(int minimum, int maximum) {
        std::uniform_int_distribution<int> dist(minimum, maximum);
        return dist(mt);
    }

    std::size_t getRandomIndex(std::size_t minimum, std::size_t maximum) {
        std::uniform_int_distribution<std::size_t> dist(minimum, maximum);
        return dist(mt);
    }

    double getRandomDouble(double minimum, double maximum) {
        std::uniform_real_distribution<double> dist(minimum, maximum);
        return dist(mt);
    }

    bool getPercentChance(double percentage) {
        std::bernoulli_distribution dist(percentage / 100.0);
        return dist(mt);
    }

    Fold getRandomFold() {
        return static_cast<Fold>(getRandomInt(0, Fold::FOLD_COUNT - 1));
    }

private:
    Random() : mt(std::random_device{}()) {}
    std::mt19937 mt;
};

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(error) << std::endl; \
            exit(1); \
        } \
    } while(0)

struct CudaPopulation{
    int generation = 0;
    int sequenceLength;
    int foldSequenceLength;
    double lastAvgFitness = 0.0;
    int stagnantCount = 0;
    double mutationRate = 0.0;

    std::vector<Fold> h_population;
    std::vector<FitnessResult> h_fitnessResults;
    std::vector<double> h_cumulativeFitness;

    Fold* d_population;
    Fold* d_offspring;
    char* d_sequence;
    FitnessResult* d_fitnessResults;
    curandState* d_states;
    curandState* d_mutation_states = nullptr;
    curandState* d_crossover_states = nullptr;

    double totalFitness = 0.0;
    double averageFitness = 0.0;
    double currentBestFitness = 0.0;
    double historicBestFitness = 0.0;
    std::vector<Fold> bestSequence;

    CudaPopulation() {
        sequenceLength = strlen(g_currentSequence);
        foldSequenceLength = sequenceLength - 2;

        // Validate sequence length
        if (sequenceLength < 3 || foldSequenceLength <= 0) {
            throw std::runtime_error("Invalid sequence length");
        }

        //Allocate host memory
        h_population.resize(POPULATION_SIZE * foldSequenceLength);
        h_fitnessResults.resize(POPULATION_SIZE);
        h_cumulativeFitness.resize(POPULATION_SIZE);
        bestSequence.resize(foldSequenceLength);

        //Allocate device memory
        CUDA_CHECK(cudaMalloc(&d_population, POPULATION_SIZE * foldSequenceLength * sizeof(Fold)));
        CUDA_CHECK(cudaMalloc(&d_offspring, POPULATION_SIZE * foldSequenceLength * sizeof(Fold)));
        CUDA_CHECK(cudaMalloc(&d_sequence, (sequenceLength + 1) * sizeof(char)));
        CUDA_CHECK(cudaMalloc(&d_fitnessResults, POPULATION_SIZE * sizeof(FitnessResult)));
        
        // // Separate random states for different operations
        // int mutationStates = POPULATION_SIZE * foldSequenceLength;
        // int crossoverStates = POPULATION_SIZE;
        
        // CUDA_CHECK(cudaMalloc(&d_mutation_states, mutationStates * sizeof(curandState)));
        // CUDA_CHECK(cudaMalloc(&d_crossover_states, crossoverStates * sizeof(curandState)));

        // Copy sequence with null terminator
        CUDA_CHECK(cudaMemcpy(d_sequence, g_currentSequence, sequenceLength * sizeof(char), cudaMemcpyHostToDevice));
        
        // Null terminate the sequence on device
        char nullChar = '\0';
        CUDA_CHECK(cudaMemcpy(d_sequence + sequenceLength, &nullChar, sizeof(char), cudaMemcpyHostToDevice));

        // // Initialize random states
        // int mutationBlocks = (mutationStates + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        // initCurandKernel<<<mutationBlocks, THREADS_PER_BLOCK>>>(d_mutation_states, time(NULL), mutationStates);
        // CUDA_CHECK(cudaDeviceSynchronize());
        
        // int crossoverBlocks = (crossoverStates + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        // initCurandKernel<<<crossoverBlocks, THREADS_PER_BLOCK>>>(d_crossover_states, time(NULL) + 12345, crossoverStates);
        // CUDA_CHECK(cudaDeviceSynchronize());
    }

    ~CudaPopulation() {
        cudaFree(d_population);
        cudaFree(d_offspring);
        cudaFree(d_sequence);
        cudaFree(d_fitnessResults);
        cudaFree(d_mutation_states);
        cudaFree(d_crossover_states);
    }

    void generateInitialPopulation() {
        auto& rng = Random::getInstance();
        
        for (int i = 0; i < POPULATION_SIZE; ++i) {
            for (int j = 0; j < foldSequenceLength; ++j) {
                h_population[i * foldSequenceLength + j] = rng.getRandomFold();
            }
        }

        CUDA_CHECK(cudaMemcpy(d_population, h_population.data(), h_population.size() * sizeof(Fold), cudaMemcpyHostToDevice));
    }

    void evaluateFitnessGPU() {
        int blocks = (POPULATION_SIZE + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        size_t sharedMemSize = 0;
        
        // Check if shared memory size is within limits
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        if (sharedMemSize > prop.sharedMemPerBlock) {
            std::cerr << "Warning: Shared memory size (" << sharedMemSize 
                      << ") exceeds limit (" << prop.sharedMemPerBlock << ")" << std::endl;
            sharedMemSize = 0;
        }

        evaluateFitnessKernel<<<blocks, THREADS_PER_BLOCK, sharedMemSize>>>(
            d_population, d_sequence, d_fitnessResults, POPULATION_SIZE, sequenceLength
        );
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_fitnessResults.data(), d_fitnessResults, POPULATION_SIZE * sizeof(FitnessResult), cudaMemcpyDeviceToHost));
    }

    void mutateGPU(float mutationRate) {
        int totalElements = POPULATION_SIZE * foldSequenceLength;
        int blocks = (totalElements + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

        mutationKernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_population, POPULATION_SIZE, sequenceLength, mutationRate, time(NULL)
        );
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void crossoverGPU() {
        int numPairs = POPULATION_SIZE / 2;
        int blocks = (numPairs + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

        crossoverKernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_population, d_offspring, POPULATION_SIZE, sequenceLength, CROSSOVER_RATE, time(NULL) + 12345
        );
        CUDA_CHECK(cudaDeviceSynchronize());

        std::swap(d_population, d_offspring);
    }

    void updateStatistics() {
        totalFitness = 0.0;
        currentBestFitness = -1.0;
        int bestIndex = -1;

        for (int i = 0; i < POPULATION_SIZE; ++i) {
            double fitness = h_fitnessResults[i].fitness;
            totalFitness += fitness;

            if (fitness > currentBestFitness) {
                currentBestFitness = fitness;
                bestIndex = i;
            }
        }

        averageFitness = totalFitness / POPULATION_SIZE;

        if (currentBestFitness > historicBestFitness) {
            historicBestFitness = currentBestFitness;

            CUDA_CHECK(cudaMemcpy(h_population.data(), d_population, h_population.size() * sizeof(Fold), cudaMemcpyDeviceToHost));

            for (int i = 0; i < foldSequenceLength; ++i) {
                bestSequence[i] = h_population[bestIndex * foldSequenceLength + i];
            }
        }
    }

    void fitnessProportionalSelection() {
        double cumulativeSum = 0.0;
        for (int i = 0; i < POPULATION_SIZE; ++i) {
            double fitness = h_fitnessResults[i].fitness;
            cumulativeSum += (totalFitness > 0.0) ? fitness : 1.0;
            h_cumulativeFitness[i] = cumulativeSum;
        }

        if (cumulativeSum > 0.0) {
            for (auto& cf : h_cumulativeFitness) {
                cf /= cumulativeSum;
            }
        }

        std::vector<Fold> tempPopulation = h_population;
        CUDA_CHECK(cudaMemcpy(tempPopulation.data(), d_population, h_population.size() * sizeof(Fold), cudaMemcpyDeviceToHost));

        auto& rng = Random::getInstance();

        for (int i = 0; i < POPULATION_SIZE; ++i) {
            double choice = rng.getRandomDouble(0.0, 1.0);
            
            int selectedIndex = 0;
            for (int j = 0; j < POPULATION_SIZE; ++j) {
                if (choice <= h_cumulativeFitness[j]) {
                    selectedIndex = j;
                    break;
                }
            }
            
            for (int j = 0; j < foldSequenceLength; ++j) {
                h_population[i * foldSequenceLength + j] = 
                    tempPopulation[selectedIndex * foldSequenceLength + j];
            }
        }

        CUDA_CHECK(cudaMemcpy(d_population, h_population.data(), h_population.size() * sizeof(Fold), cudaMemcpyHostToDevice));
    }

    void tournamentSelection() {
        const int tournamentSize = TOURNAMENT_SIZE;
        std::vector<Fold> tempPopulation = h_population;

        auto& rng = Random::getInstance();

        for (int i = 0; i < POPULATION_SIZE; ++i) {
            int bestIndex = rng.getRandomInt(0, POPULATION_SIZE -1);
            double bestFitness = h_fitnessResults[bestIndex].fitness;

            for (int j = 0; j < tournamentSize; ++j) {
                int candidateIndex = rng.getRandomInt(0, POPULATION_SIZE - 1);
                if (h_fitnessResults[candidateIndex].fitness > bestFitness) {
                    bestIndex = candidateIndex;
                    bestFitness = h_fitnessResults[candidateIndex].fitness;
                }
            }
            for (int h = 0; h < foldSequenceLength; ++h) {
                h_population[i * foldSequenceLength + h] = tempPopulation[bestIndex * foldSequenceLength + h];
            }
        }

        CUDA_CHECK(cudaMemcpy(d_population, h_population.data(), h_population.size() * sizeof(Fold), cudaMemcpyHostToDevice));
    }

    void elitistTournamentSelection() {
        const int eliteCount = POPULATION_SIZE * ELITE_RATE;
        
        CUDA_CHECK(cudaMemcpy(h_population.data(), d_population, 
                            h_population.size() * sizeof(Fold), cudaMemcpyDeviceToHost));
        
        std::vector<std::pair<double, int>> fitnessIndices;
        for (int i = 0; i < POPULATION_SIZE; ++i) {
            fitnessIndices.push_back({h_fitnessResults[i].fitness, i});
        }
        
        std::sort(fitnessIndices.begin(), fitnessIndices.end(), 
                [](const auto& a, const auto& b) { return a.first > b.first; });
        
        std::vector<Fold> newPopulation(h_population.size());
        
        for (int e = 0; e < eliteCount; ++e) {
            int eliteIdx = fitnessIndices[e].second;
            for (int j = 0; j < foldSequenceLength; ++j) {
                newPopulation[e * foldSequenceLength + j] = 
                    h_population[eliteIdx * foldSequenceLength + j];
            }
        }
        
        auto& rng = Random::getInstance();
        const int tournamentSize = TOURNAMENT_SIZE;
        
        for (int i = eliteCount; i < POPULATION_SIZE; ++i) {
            int bestIdx = rng.getRandomInt(0, POPULATION_SIZE - 1);
            double bestFitness = h_fitnessResults[bestIdx].fitness;
            
            for (int t = 1; t < tournamentSize; ++t) {
                int candidateIdx = rng.getRandomInt(0, POPULATION_SIZE - 1);
                if (h_fitnessResults[candidateIdx].fitness > bestFitness) {
                    bestIdx = candidateIdx;
                    bestFitness = h_fitnessResults[candidateIdx].fitness;
                }
            }
            
            for (int j = 0; j < foldSequenceLength; ++j) {
                newPopulation[i * foldSequenceLength + j] = h_population[bestIdx * foldSequenceLength + j];
            }
        }

        CUDA_CHECK(cudaMemcpy(d_population, newPopulation.data(), newPopulation.size() * sizeof(Fold), cudaMemcpyHostToDevice));
    }

    std::string writePopulationToFile() {
        std::filesystem::create_directories("results/csv");
        
        std::ostringstream ss;
        ss << "results/csv/"
        << getCurrentSequeneceName()
        << "_g_" << GENERATIONS_COUNT
        << "_p_" << POPULATION_SIZE
        << "_o_" << getCurrentSequenceOptimalValue()
        << "_run_" << g_current_run
        << "_s_" << getCurrentStrategyName()
        << "_" << g_timestamp
        << ".csv";
        
        std::string filename = ss.str();
        bool hasData = fileExistsAndNotEmpty(filename);
        
        std::ofstream file(filename, std::ios::app);
        if (!file.is_open()) {
            std::cerr << "Error: Could not create or open file: " << filename << "\n";
            return "";
        }
        
        // Write header if file is new
        if (!hasData) {
            file << "Generation;Average Fitness;Current Best Fitness;Historic Best Fitness;"
                << "Historic Best Hydrophobic Neighbour Count;Historic Best Overlapping Acids Count;Mutation Rate\n";
        }
        
        const auto& bestResult = h_fitnessResults[getBestIndex()];
        file << generation << ";"
            << averageFitness << ";"
            << currentBestFitness << ";"
            << historicBestFitness << ";"
            << bestResult.hydrophobic << ";"
            << bestResult.overlaps << ";"
            << mutationRate << "\n";
        
        file.close();
        return filename;
    }

    void incrementRunCounter() {
        g_current_run++;
    }
    
    bool fileExistsAndNotEmpty(const std::string& filename) {
        std::ifstream file(filename, std::ios::ate);
        if (!file.is_open()) return false;
        return file.tellg() > 0;
    }

    int getBestIndex() const {
        int bestIndex = 0;
        double bestFitness = h_fitnessResults[0].fitness;
        
        for (int i = 1; i < POPULATION_SIZE; ++i) {
            if (h_fitnessResults[i].fitness > bestFitness) {
                bestFitness = h_fitnessResults[i].fitness;
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    float getLinearDecayMutationRate(int currentGeneration) {
        float minMutationRate = 0.05f;
        return MUTATION_RATE - ((MUTATION_RATE - minMutationRate) * (float)currentGeneration / (float)GENERATIONS_COUNT);
    }

    std::vector<Fold> getBestSequence() const {
        return bestSequence;
    }
    
    void printBestSequence() const {
        std::cout << "Best sequence: ";
        for (auto fold : bestSequence) {
            switch (fold) {
                case FWD:   std::cout << "F"; break;
                case LEFT:  std::cout << "L"; break;
                case RIGHT: std::cout << "R"; break;
            }
        }
        std::cout << std::endl;
    }

    std::string runGeneticAlgorithm() {
        std::cout << "====== CUDA Genetic Algorithm ======" << std::endl;
        std::cout << "Running with following configuration:" << std::endl;
        std::cout << "> Protein Sequence: " << g_currentSequence << std::endl;
        std::cout << "> Generations: " << GENERATIONS_COUNT << std::endl;
        std::cout << "> Population: " << POPULATION_SIZE << std::endl;
        std::cout << "> Sequence Length: " << sequenceLength << std::endl;
        std::cout << "> Selection Strategy: " << getCurrentStrategyName() << std::endl;
        std::cout << "====================================" << std::endl;
        
        generateInitialPopulation();
        std::string filename;

        auto startTime = std::chrono::high_resolution_clock::now();

        for (generation = 0; generation < GENERATIONS_COUNT; ++generation) {
            evaluateFitnessGPU();

            updateStatistics();
            
            if (g_currentSelectionStrategy == SelectionStrategy::ELITISM) elitistTournamentSelection();
            if (g_currentSelectionStrategy == SelectionStrategy::FITNESS_PROPORTIONAL) fitnessProportionalSelection();
            if (g_currentSelectionStrategy == SelectionStrategy::TOURNAMENT) tournamentSelection();

            crossoverGPU();

            mutationRate = getLinearDecayMutationRate(generation);

            mutateGPU(mutationRate);

            filename = writePopulationToFile();

            if (generation % 10 == 0 || generation == GENERATIONS_COUNT - 1) {
                auto currentTime = std::chrono::high_resolution_clock::now();
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(currentTime - startTime);
                
                std::cout << "Gen: " << generation + 1 << "/" << GENERATIONS_COUNT
                    << " | Best: " << std::fixed << std::setprecision(4) << currentBestFitness
                    << " | Avg: " << averageFitness
                    << " | MutRate: " << mutationRate << "%"
                    << " | Time: " << elapsed.count() << "ms" << std::endl;
            }
        }

        auto endTime = std::chrono::high_resolution_clock::now();
        auto totalTime = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
        std::cout << "Total execution time: " << totalTime.count() << "ms" << std::endl;

        return filename;
    }
};

std::vector<Coordinate> generateCoordinatesHost(const std::vector<Fold>& sequence) {
    std::vector<Coordinate> coordinates;
    coordinates.push_back(Coordinate(0, 0));
    coordinates.push_back(Coordinate(0, 1));

    int dx = 0, dy = 1;

    for (size_t i = 0; i < sequence.size(); ++i) {
        Fold fold = sequence[i];

        if (fold == LEFT) {
            int tmp = dx;
            dx = -dy;
            dy = tmp;
        } else if (fold == RIGHT) {
            int tmp = dx;
            dx = dy;
            dy = -tmp;
        }

        Coordinate prev = coordinates.back();
        coordinates.push_back(Coordinate(prev.x + dx, prev.y + dy));
    }

    return coordinates;
}

std::vector<std::pair<int, int>> getHydrophobicNeighbours(const std::vector<Coordinate>& coordinates) {
    std::vector<std::pair<int, int>> neighbors;
    
    for (int i = 0; i < coordinates.size(); ++i) {
        if (g_currentSequence[i] == '0') continue;
        
        for (int j = i + 2; j < coordinates.size(); ++j) {
            if (g_currentSequence[j] == '0') continue;
            
            int dx = abs(coordinates[i].x - coordinates[j].x);
            int dy = abs(coordinates[i].y - coordinates[j].y);
            
            if ((dx + dy) == 1) {
                neighbors.push_back({i, j});
            }
        }
    }
    
    return neighbors;
}

void DrawSawLineThick(Vector2 start, Vector2 end, float amplitude, float wavelength, float thickness, Color color) {
    Vector2 dir = { end.x - start.x, end.y - start.y };
    float length = sqrtf(dir.x * dir.x + dir.y * dir.y);

    if (length < 0.001f) return; // Avoid division by zero

    dir.x /= length;
    dir.y /= length;

    Vector2 perp = { -dir.y, dir.x };

    bool up = true;
    Vector2 prevPoint = start;

    for (float dist = wavelength; dist < length; dist += wavelength) {
        Vector2 base = { start.x + dir.x * dist, start.y + dir.y * dist };

        Vector2 tip = {
                base.x + perp.x * (up ? amplitude : -amplitude),
                base.y + perp.y * (up ? amplitude : -amplitude)
        };

        DrawLineEx(prevPoint, tip, thickness, color);
        prevPoint = tip;
        up = !up;
    }

    DrawLineEx(prevPoint, end, thickness, color);
}

std::string getCurrentTimestamp() {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);

    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t), "%Y-%m-%d_%H-%M-%S");
    return ss.str();
}

void renderSequence(const std::vector<Fold>& foldSequence) {
    const int windowWidth = WINDOW_WIDTH;
    const int windowHeight = WINDOW_HEIGHT;
    const float padding = 50.0f;

    std::vector<Coordinate> sequenceCoordinates = generateCoordinatesHost(foldSequence);
    std::vector<std::pair<int, int>> hydrophobicNeighbours = getHydrophobicNeighbours(sequenceCoordinates);

    SetTraceLogLevel(LOG_NONE);
    InitWindow(windowWidth, windowHeight, "Sequence");

    RenderTexture2D target = LoadRenderTexture(windowWidth, windowHeight);

    float minX = sequenceCoordinates[0].x;
    float minY = sequenceCoordinates[0].y;
    float maxX = sequenceCoordinates[0].x;
    float maxY = sequenceCoordinates[0].y;

    for (auto& coord : sequenceCoordinates) {
        if (coord.x < minX) minX = coord.x;
        if (coord.y < minY) minY = coord.y;
        if (coord.x > maxX) maxX = coord.x;
        if (coord.y > maxY) maxY = coord.y;
    }

    float dataWidth  = maxX - minX;
    float dataHeight = maxY - minY;

    // Avoid division by zero
    if (dataWidth < 0.001f) dataWidth = 1.0f;
    if (dataHeight < 0.001f) dataHeight = 1.0f;

    float scaleX = (windowWidth  - 2 * padding) / dataWidth;
    float scaleY = (windowHeight - 2 * padding) / dataHeight;
    float scale  = std::min(scaleX, scaleY);

    float offsetX = -minX;
    float offsetY = -minY;

    float extraX = (windowWidth  - dataWidth  * scale) / 2;
    float extraY = (windowHeight - dataHeight * scale) / 2;

    const float pointSize = 60.0f;
    const float pointHalf = pointSize / 2.0f;

    bool imageSaved = false;

    while (!WindowShouldClose()) {

        BeginTextureMode(target);
        ClearBackground(RAYWHITE);

        const int textStartY = 10;
        const int textSpacing = 25;
        const int fontSize = 20;
        const int textPadding = 10;

        DrawText(TextFormat("CUDA Accelerated Protein Folding"), textPadding, textStartY, fontSize, BLUE);
        DrawText(TextFormat("Hydrophobic Neighbours: %d", (int)hydrophobicNeighbours.size()), 
                textPadding, textStartY + textSpacing, fontSize, BLACK);

        for (size_t i = 0; i + 1 < sequenceCoordinates.size(); i++) {
            float screenX1 = (sequenceCoordinates[i].x + offsetX) * scale + extraX;
            float screenY1 = windowHeight - ((sequenceCoordinates[i].y + offsetY) * scale + extraY);
            float screenX2 = (sequenceCoordinates[i + 1].x + offsetX) * scale + extraX;
            float screenY2 = windowHeight - ((sequenceCoordinates[i + 1].y + offsetY) * scale + extraY);
            DrawLineEx({screenX1, screenY1}, {screenX2, screenY2}, 3.0f, BLACK);
        }

        for (auto& neighbours : hydrophobicNeighbours) {
            const auto& A = sequenceCoordinates[neighbours.first];
            const auto& B = sequenceCoordinates[neighbours.second];

            float screenX1 = (A.x + offsetX) * scale + extraX;
            float screenY1 = windowHeight - ((A.y + offsetY) * scale + extraY);
            float screenX2 = (B.x + offsetX) * scale + extraX;
            float screenY2 = windowHeight - ((B.y + offsetY) * scale + extraY);
            DrawSawLineThick({screenX1, screenY1}, {screenX2, screenY2}, 10.0f, 10.0f, 3.0f, RED);
        }

        for (int i = 0; i < sequenceCoordinates.size(); i++) {
            auto &coord = sequenceCoordinates[i];
            float screenX = (coord.x + offsetX) * scale + extraX;
            float screenY = windowHeight - ((coord.y + offsetY) * scale + extraY);

            if (g_currentSequence[i] == '1') {
                DrawRectangle(screenX - pointHalf, screenY - pointHalf, pointSize, pointSize, BLACK);
            }
            else if (g_currentSequence[i] == '0') {
                DrawRectangle(screenX - pointHalf, screenY - pointHalf, pointSize, pointSize, WHITE);
                DrawRectangleLines(screenX - pointHalf, screenY - pointHalf, pointSize, pointSize, BLACK);
            }

            float textOffset = 5.0f;

            if (g_currentSequence[i] == '1') {
                DrawText(TextFormat("%d", i), screenX - pointHalf + textOffset, screenY - pointHalf + textOffset, 20, WHITE);
            }
            else if (g_currentSequence[i] == '0') {
                DrawText(TextFormat("%d", i), screenX - pointHalf + textOffset, screenY - pointHalf + textOffset, 20, BLACK);
            }
        }

        EndTextureMode();

        BeginDrawing();
        ClearBackground(RAYWHITE);
        DrawTextureRec(target.texture, {0, 0, windowWidth, -windowHeight}, {0, 0}, WHITE);
        EndDrawing();

        if (!imageSaved) {
            Image image = LoadImageFromTexture(target.texture);
            ImageFlipVertical(&image);

            std::filesystem::create_directory("./results");

            std::stringstream ss;
            ss << "./results/sequence_" << g_timestamp << ".png";
            std::string filename = ss.str();
            ExportImage(image, filename.c_str());
            UnloadImage(image);
            imageSaved = true;
        }
    }
    UnloadRenderTexture(target);
    CloseWindow();
}

int main() {
    g_timestamp = getCurrentTimestamp();
    g_sequenceLength = strlen(g_currentSequence);
    auto start = std::chrono::steady_clock::now();
    
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "No CUDA devices found! Falling back to CPU version." << std::endl;
        return 1;
    }
    
    cudaDeviceProp cudaProp;
    CUDA_CHECK(cudaGetDeviceProperties(&cudaProp, 0));
    std::cout << "Using CUDA Device: " << cudaProp.name << std::endl;
    std::cout << "Compute Capability: " << cudaProp.major << "." << cudaProp.minor << std::endl;
    std::cout << "Max Threads Per Block: " << cudaProp.maxThreadsPerBlock << std::endl;
    std::cout << "Multiprocessors: " << cudaProp.multiProcessorCount << std::endl;
    
    try {
        int targetNeighbours = getCurrentSequenceOptimalValue();
        
        std::vector<std::string> allFilePaths;
        std::vector<int> finalNeighbours;
        std::vector<int> finalFitness;
        
        for (int run = 0; run < NUM_RUNS; run++) {
            std::cout << "\n" << std::string(60, '=') << std::endl;
            std::cout << "Starting Run " << (run + 1) << " of " << NUM_RUNS << std::endl;
            std::cout << std::string(60, '=') << std::endl;
            
            CudaPopulation population;
            
            std::string filePath = population.runGeneticAlgorithm();
            allFilePaths.push_back(filePath);
            
            std::vector<Fold> bestSequence = population.getBestSequence();
            population.printBestSequence();
            
            std::vector<Coordinate> coordinates = generateCoordinatesHost(bestSequence);
            std::vector<std::pair<int, int>> hydrophobicNeighbors = getHydrophobicNeighbours(coordinates);
            
            std::cout << "Run " << (run + 1) << " Results:" << std::endl;
            if (hydrophobicNeighbors.size() < targetNeighbours) {
                std::cout << "\033[33mHydrophobic Neighbours: " << hydrophobicNeighbors.size() << "\033[0m" << std::endl;
            } else {
                std::cout << "\033[32mHydrophobic Neighbours: " << hydrophobicNeighbors.size() << "\033[0m" << std::endl;
            }
            
            std::cout << "Historic Best Fitness: " << population.historicBestFitness << std::endl;
            
            finalNeighbours.push_back(hydrophobicNeighbors.size());
            finalFitness.push_back(population.historicBestFitness);
            
            // Render sequence if it meets target
            if (hydrophobicNeighbors.size() == targetNeighbours) {
                renderSequence(bestSequence);
            }
        }
        
        auto end = std::chrono::steady_clock::now();
        auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        auto elapsedS = std::chrono::duration_cast<std::chrono::seconds>(end - start);
        
        // Print summary statistics
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "SUMMARY OF ALL RUNS" << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        std::cout << "Total elapsed time: " << elapsedMs.count() << " ms (" << elapsedS.count() << " s)\n";
        std::cout << "Average time per run: " << (elapsedMs.count() / NUM_RUNS) << " ms\n";
        
        // Calculate statistics
        int totalNeighbours = 0, totalFitness = 0;
        int minNeighbours = *std::min_element(finalNeighbours.begin(), finalNeighbours.end());
        int maxNeighbours = *std::max_element(finalNeighbours.begin(), finalNeighbours.end());
        int minFitness = *std::min_element(finalFitness.begin(), finalFitness.end());
        int maxFitness = *std::max_element(finalFitness.begin(), finalFitness.end());
        
        for (int i = 0; i < NUM_RUNS; i++) {
            totalNeighbours += finalNeighbours[i];
            totalFitness += finalFitness[i];
        }
        
        double avgNeighbours = static_cast<double>(totalNeighbours) / NUM_RUNS;
        double avgFitness = static_cast<double>(totalFitness) / NUM_RUNS;
        
        std::cout << "\nHydrophobic Neighbours Statistics:" << std::endl;
        std::cout << "  Average: " << avgNeighbours << std::endl;
        std::cout << "  Min: " << minNeighbours << std::endl;
        std::cout << "  Max: " << maxNeighbours << std::endl;
        
        std::cout << "\nFitness Statistics:" << std::endl;
        std::cout << "  Average: " << avgFitness << std::endl;
        std::cout << "  Min: " << minFitness << std::endl;
        std::cout << "  Max: " << maxFitness << std::endl;
        
        int successfulRuns = 0;
        for (int neighbours : finalNeighbours) {
            if (neighbours == targetNeighbours) successfulRuns++;
        }
        std::cout << "\nSuccess Rate: " << successfulRuns << "/" << NUM_RUNS 
                  << " (" << (100.0 * successfulRuns / NUM_RUNS) << "%)" << std::endl;
        
        // Run the Python plotting script with all file paths
        std::string command = "python graph_script.py";
        for (const auto& path : allFilePaths) {
            command += " \"" + path + "\"";
        }
        
        int result = system(command.c_str());
        if (result != 0) {
            std::cerr << "Failed to run Python plotting script." << std::endl;
        }
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    std::cout << "Finished successfully" << std::endl;
    return 0;
}