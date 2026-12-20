#include "cars.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>

namespace {

using Cells = std::vector<std::string>;
struct TableRow {
    Cells cells;
    std::string caption;
};

std::string number(double value, int decimals = -1){
    std::ostringstream out;
    if(decimals < 0){
        out << std::setprecision(12);
    } else{
        out << std::fixed << std::setprecision(decimals);
    }
    out << value;
    return out.str();
}

std::string deviation(double value){
    if(std::abs(value) < 0.005){
        return "0.00%";
    }
    return (value > 0 ? "+" : "") + number(value, 2) + '%';
}

std::size_t width(std::string_view text){
    return std::count_if(text.begin(), text.end(), [](unsigned char byte){
        return (byte & 0xc0) != 0x80; // Считаем начальные байты символов UTF-8
    });
}

template <typename RowAt>
void printTable(const Cells& header, std::size_t size, RowAt rowAt){
    std::vector<std::size_t> widths(header.size());
    const auto measure = [&widths](const Cells& cells){
        for(std::size_t i = 0; i < cells.size(); ++i){
            widths[i] = std::max(widths[i], width(cells[i]));
        }
    };
    measure(header);
    for(std::size_t i = 0; i < size; ++i){
        measure(rowAt(i).cells);
    }

    const auto print = [&widths](const Cells& cells){
        for(std::size_t i = 0; i < cells.size(); ++i){
            const auto bytes = widths[i] + cells[i].size() - width(cells[i]);
            std::cout << (i == 0 ? "" : "  ") << (i == 1 ? std::left : std::right)
                      << std::setw(static_cast<int>(bytes)) << cells[i];
        }
        std::cout << '\n';
    };
    print(header);
    const auto tableWidth = std::accumulate(widths.begin(), widths.end(), 2 * (header.size() - 1));
    std::cout << std::string(tableWidth, '-') << '\n';
    for(std::size_t i = 0; i < size; ++i){
        const auto row = rowAt(i);
        print(row.cells);
        if(!row.caption.empty()){
            std::cout << "    " << row.caption << '\n';
        }
    }
}

} // namespace

void printCounts(const Dataset& data){
    std::cout << "Прочитано объявлений: " << data.rows << '\n'
              << "Подержанных объявлений: " << data.used << '\n'
              << "Прошли фильтр по истории: " << data.passedHistory << '\n'
              << "Прошли проверку обязательных полей: " << data.passedRequired << '\n'
              << "Удалено повторов по VIN: " << data.passedRequired - data.unique << '\n'
              << "Уникальных машин после отбора: " << data.unique << '\n';
}

void printNeighbors(const GroupKey& key, const std::vector<Car>& group, const Car& target, std::size_t limit){
    std::vector<Neighbor> neighbors;
    const auto candidateCount = findNearest(group, target, neighbors, limit, 1);
    std::cout << "VIN выбранной машины: " << target.vin << '\n'
              << "Марка, модель и комплектация: " << key[0] << " / " << key[1] << " / " << key[2] << '\n'
              << "Модельный год: " << number(target.year, 0) << '\n'
              << "Пробег в милях: " << number(target.mileage) << '\n'
              << "Машин в группе: " << group.size() << '\n'
              << "Кандидатов в пределах двух модельных лет: " << candidateCount << '\n';
    std::cout << "Строка 0 — выбранная машина.\n";
    printTable({"№", "VIN", "Год", "Пробег, миль", "Расстояние", "Цена, $"}, neighbors.size() + 1, [&](std::size_t i){
        const auto [car, distance] = i == 0 ? Neighbor{&target, 0} : neighbors[i - 1];
        return TableRow{{std::to_string(i), car->vin, number(car->year, 0), number(car->mileage),
                         number(distance), number(car->price, 2)}, {}};
    });

    std::string median = "—";
    std::string difference = "—";
    if(!neighbors.empty()){
        std::vector<double> prices;
        const auto valuation = comparePrice(target, neighbors, prices);
        median = number(valuation.medianPrice, 2);
        difference = deviation(valuation.deviation);
    }
    std::cout << "Цена выбранной машины, $: " << number(target.price, 2) << '\n'
              << "Медиана цен аналогов, $: " << median << '\n'
              << "Отклонение цены от медианы: " << difference << '\n';
}

void printRanking(const Ranking& ranking, std::size_t totalCars){
    std::cout << "Машин с 30 аналогами: " << ranking.evaluated << '\n'
              << "Машин, которым не хватило аналогов: " << totalCars - ranking.evaluated << '\n'
              << "Машин с ценой ниже медианы: " << ranking.belowMedian << '\n';
    if(ranking.top.empty()){
        std::cout << "Рейтинг пуст.\n";
        return;
    }
    printTable({"№", "VIN", "Год", "Пробег, миль", "Цена, $", "Медиана, $", "Отклонение"}, ranking.top.size(), [&](std::size_t i){
        const auto& [key, car, value] = ranking.top[i];
        return TableRow{{std::to_string(i + 1), car->vin, number(car->year, 0), number(car->mileage),
                         number(car->price, 2), number(value.medianPrice, 2), deviation(value.deviation)},
                        (*key)[0] + " / " + (*key)[1] + " / " + (*key)[2]};
    });
}
