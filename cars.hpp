#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

inline constexpr std::size_t neighborCount = 30;

struct Car {
    std::string vin;
    double year = 0;
    double mileage = 0;
    double price = 0;
    std::size_t index = 0;
};

using GroupKey = std::array<std::string, 3>;
using CarGroups = std::map<GroupKey, std::vector<Car>>;

struct Dataset {
    CarGroups groups;
    std::string_view vinRejection;
    std::size_t rows = 0;
    std::size_t used = 0;
    std::size_t passedHistory = 0;
    std::size_t passedRequired = 0;
    std::size_t unique = 0;
};

struct Neighbor {
    const Car* car;
    double distance;
};

struct Valuation {
    double medianPrice;
    double deviation;
};

struct RankedCar {
    const GroupKey* key;
    const Car* car;
    Valuation valuation;
};

struct Ranking {
    std::size_t evaluated = 0;
    std::size_t belowMedian = 0;
    std::vector<RankedCar> top;
};

std::string_view trim(std::string_view text);
Dataset loadDataset(const char* path, bool buildGroups, std::string_view requestedVin);
std::size_t findNearest(const std::vector<Car>& group, const Car& target, std::vector<Neighbor>& neighbors,
                        std::size_t limit, std::size_t minimum);
Valuation comparePrice(const Car& target, const std::vector<Neighbor>& neighbors, std::vector<double>& prices);
Ranking rankCars(const Dataset& dataset, std::size_t topCount, int rank, int processCount);

void printCounts(const Dataset& dataset);
void printNeighbors(const GroupKey& key, const std::vector<Car>& group, const Car& target, std::size_t limit);
void printRanking(const Ranking& ranking, std::size_t totalCars);
