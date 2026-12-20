#include "cars.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>

#ifdef COURSE_MPI
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#endif

namespace {
constexpr double yearWindow = 2;
constexpr double mileageScale = 20'000;

bool betterRank(const RankedCar& left, const RankedCar& right){
    return std::tie(left.valuation.deviation, left.car->vin) <
           std::tie(right.valuation.deviation, right.car->vin);
}

Valuation valuationFor(const Car& car, double median){
    return {median, (car.price - median) / median * 100.0};
}

void keepBest(std::vector<RankedCar>& top, const RankedCar& entry, std::size_t topCount){
    if(top.size() < topCount){
        top.push_back(entry);
        std::push_heap(top.begin(), top.end(), betterRank);
    } else if(betterRank(entry, top.front())){
        std::pop_heap(top.begin(), top.end(), betterRank); // Переносим худшую строку в конец кучи
        top.back() = entry;
        std::push_heap(top.begin(), top.end(), betterRank);
    }
}

#ifdef COURSE_MPI
Ranking gatherRanking(const Ranking& local, const CarGroups& groups, std::size_t totalCars,
                      std::size_t topCount, int rank, int processCount){
    const unsigned long long localCounts[] = {local.evaluated, local.belowMedian};
    unsigned long long globalCounts[2] = {};
    MPI_Reduce(localCounts, globalCounts, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    std::vector<std::uint64_t> ids;
    std::vector<double> medians;
    for(const auto& entry : local.top){
        ids.push_back(entry.car->index);
        medians.push_back(entry.valuation.medianPrice);
    }
    const auto localSize = static_cast<int>(ids.size());
    std::vector<int> sizes(processCount), offsets(processCount);
    MPI_Gather(&localSize, 1, MPI_INT, sizes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    int totalSize = 0;
    for(int index = 0; index < processCount; ++index){
        offsets[index] = totalSize;
        totalSize += sizes[index];
    }
    std::vector<std::uint64_t> allIds(totalSize);
    std::vector<double> allMedians(totalSize);
    MPI_Gatherv(ids.data(), localSize, MPI_UINT64_T, allIds.data(), sizes.data(), offsets.data(), MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Gatherv(medians.data(), localSize, MPI_DOUBLE, allMedians.data(), sizes.data(), offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    Ranking global;
    if(rank == 0){
        global.evaluated = globalCounts[0];
        global.belowMedian = globalCounts[1];
        std::vector<RankedCar> byIndex(totalCars);
        for(const auto& [key, cars] : groups){
            for(const auto& car : cars){
                byIndex[car.index] = {&key, &car, {}}; // Индексы одинаковы на всех рангах
            }
        }
        for(std::size_t i = 0; i < allIds.size(); ++i){
            auto entry = byIndex[allIds[i]];
            entry.valuation = valuationFor(*entry.car, allMedians[i]);
            keepBest(global.top, entry, topCount);
        }
    }
    return global;
}
#endif

} // namespace

std::size_t findNearest(const std::vector<Car>& group, const Car& target, std::vector<Neighbor>& neighbors,
                        std::size_t limit, std::size_t minimum){
    neighbors.clear();
    const auto first = std::lower_bound(group.begin(), group.end(), target.year - yearWindow, // Группа уже отсортирована по году
        [](const Car& car, double year){ return car.year < year; });
    const auto last = std::upper_bound(first, group.end(), target.year + yearWindow,
        [](double year, const Car& car){ return year < car.year; });
    const auto candidateCount = static_cast<std::size_t>(last - first) - 1;
    if(candidateCount < minimum){
        return candidateCount;
    }

    for(auto candidate = first; candidate != last; ++candidate){
        if(&*candidate == &target){
            continue;
        }
        const double yearDifference = std::abs(candidate->year - target.year);
        const double mileageDifference = std::abs(candidate->mileage - target.mileage);
        const double distance = yearDifference + mileageDifference / mileageScale;
        neighbors.push_back({&*candidate, distance});
    }

    const auto count = std::min(limit, candidateCount);
    std::partial_sort(neighbors.begin(), neighbors.begin() + count, neighbors.end(),
        [](const Neighbor& left, const Neighbor& right){
            return std::tie(left.distance, left.car->vin) < std::tie(right.distance, right.car->vin);
        });
    neighbors.resize(count);
    return candidateCount;
}

Valuation comparePrice(const Car& target, const std::vector<Neighbor>& neighbors, std::vector<double>& prices){
    prices.resize(neighbors.size());
    for(std::size_t index = 0; index < prices.size(); ++index){
        prices[index] = neighbors[index].car->price;
    }
    std::sort(prices.begin(), prices.end());

    const auto middle = prices.size() / 2;
    const double lower = prices[(prices.size() - 1) / 2];
    return valuationFor(target, lower + (prices[middle] - lower) / 2.0);
}

Ranking rankCars(const Dataset& dataset, std::size_t topCount, int rank, int processCount){
    std::vector<const CarGroups::value_type*> jobs;
    for(const auto& group : dataset.groups){
        if(group.second.size() > neighborCount){
            jobs.push_back(&group);
        }
    }
    std::stable_sort(jobs.begin(), jobs.end(), [](const auto* first, const auto* second){
        return first->second.size() > second->second.size();
    });

    Ranking ranking;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        Ranking local;
        std::vector<Neighbor> neighbors;
        std::vector<double> prices;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for(std::size_t index = rank; index < jobs.size(); index += processCount){
            const auto& [key, cars] = *jobs[index];
            for(const auto& car : cars){
                if(findNearest(cars, car, neighbors, neighborCount, neighborCount) < neighborCount){
                    continue;
                }
                ++local.evaluated;
                const auto valuation = comparePrice(car, neighbors, prices);
                if(valuation.deviation < 0){
                    ++local.belowMedian;
                    keepBest(local.top, {&key, &car, valuation}, topCount);
                }
            }
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            ranking.evaluated += local.evaluated;
            ranking.belowMedian += local.belowMedian;
            for(const auto& entry : local.top){
                keepBest(ranking.top, entry, topCount);
            }
        }
    }
#ifdef COURSE_MPI
    if(processCount > 1){
        ranking = gatherRanking(ranking, dataset.groups, dataset.unique, topCount, rank, processCount);
    }
#endif
    std::sort_heap(ranking.top.begin(), ranking.top.end(), betterRank);
    return ranking;
}
