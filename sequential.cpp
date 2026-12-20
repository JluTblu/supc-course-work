#include "cars.hpp"

#include <algorithm>
#include <charconv>
#include <iostream>
#include <stdexcept>

#ifdef COURSE_MPI
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#endif

namespace {

void printUsage(std::ostream& out, std::string_view command){
    out << "Команды запуска\n"
        << "  " << command << " [путь_к_CSV]                — счётчики отбора, по умолчанию data/cars.csv\n"
        << "  " << command << " путь_к_CSV VIN [--top N]    — оценка по VIN, по умолчанию до 30 аналогов\n"
        << "  " << command << " путь_к_CSV --top [N]        — рейтинг, по умолчанию 10 машин\n"
        << "  " << command << " --help                      — эта справка\n";
}

int runProgram(int argc, char* argv[], int rank, int processCount){
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    const auto query = argc >= 3 ? trim(argv[2]) : std::string_view{};
    const bool rankAll = query == "--top";
    const bool marketLimit = argc == 4 && rankAll;
    const bool vinLimit = argc == 5 && !rankAll && std::string_view(argv[3]) == "--top";
    if(help || (argc > 3 && !marketLimit && !vinLimit)){
        if(rank == 0){
            printUsage(help ? std::cout : std::cerr, argv[0]);
        }
        return help ? 0 : 1;
    }

    std::size_t topCount = rankAll ? 10 : neighborCount;
    if(marketLimit || vinLimit){
        const std::string_view argument = argv[argc - 1];
        const char* end = argument.data() + argument.size();
        const auto parsed = std::from_chars(argument.data(), end, topCount);
        if(parsed.ec != std::errc{} || parsed.ptr != end || topCount == 0){
            if(rank == 0){
                std::cerr << "Параметр N должен быть целым положительным числом.\n";
            }
            return 1;
        }
    }

    if(rank != 0 && !rankAll){
        return 0;
    }
    if(argc >= 3 && query.empty()){
        std::cerr << "Укажите VIN машины или режим --top.\n";
        return 1;
    }

    try{
        const char* path = argc >= 2 ? argv[1] : "data/cars.csv";
        auto data = loadDataset(path, !query.empty(), rankAll ? std::string_view{} : query);
        if(rank == 0){
            printCounts(data);
            if(!query.empty()){
                std::cout << "Групп по марке, модели и комплектации: " << data.groups.size() << '\n';
            }
        }
        if(query.empty()){
            return 0;
        }
        if(rankAll){
            const auto ranking = rankCars(data, topCount, rank, processCount);
            if(rank == 0){
                printRanking(ranking, data.unique);
            }
            return 0;
        }
        for(const auto& [key, cars] : data.groups){
            const auto car = std::find_if(cars.begin(), cars.end(), [query](const Car& item){
                return item.vin == query;
            });
            if(car != cars.end()){
                printNeighbors(key, cars, *car, topCount);
                return 0;
            }
        }
        if(data.vinRejection.empty()){
            std::cerr << "VIN " << query << " не найден в CSV.\n";
        } else{
            std::cerr << "VIN " << query << " найден, но объявление отсеяно, поскольку " << data.vinRejection << ".\n";
        }
    } catch(const std::runtime_error& error){
        std::cerr << error.what() << '\n';
    }
    return 1;
}

} // namespace

int main(int argc, char* argv[]){
    int rank = 0;
    int processCount = 1;
#ifdef COURSE_MPI
    int provided = MPI_THREAD_SINGLE;
    if(MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS){
        std::cerr << "Не удалось запустить Open MPI.\n";
        return 1;
    }
    if(provided < MPI_THREAD_FUNNELED){
        std::cerr << "Open MPI не поддержал режим MPI_THREAD_FUNNELED для запуска с потоками.\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);
#endif
    const int status = runProgram(argc, argv, rank, processCount);
#ifdef COURSE_MPI
    if(status != 0 && processCount > 1){
        MPI_Abort(MPI_COMM_WORLD, status);
    }
    MPI_Finalize();
#endif
    return status;
}
