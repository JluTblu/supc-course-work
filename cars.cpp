#include "cars.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace {

using CsvRow = std::array<std::string, 19>;
const CsvRow carsHeader = {
    "vin", "make_name", "model_name", "trim_name", "year", "mileage",
    "body_type", "engine_displacement", "horsepower", "fuel_type",
    "transmission", "wheel_system", "dealer_zip", "owner_count",
    "has_accidents", "frame_damaged", "salvage", "is_new", "price"
};

enum Column : std::size_t {
    Vin = 0, Make = 1, Model = 2, Trim = 3, Year = 4, Mileage = 5,
    HasAccidents = 14, FrameDamaged = 15, Salvage = 16, IsNew = 17, Price = 18
};

bool readCsvRow(std::istream& input, CsvRow& row){
    for(auto& field : row){
        field.clear();
    }
    std::size_t column = 0;
    bool quoted = false;
    std::string line;
    while(std::getline(input, line)){
        const bool crlf = !line.empty() && line.back() == '\r';
        if(crlf){
            line.pop_back();
        }
        for(std::size_t i = 0; i < line.size(); ++i){
            const char ch = line[i];
            auto& field = row[column];
            if(quoted){
                if(ch != '"'){
                    field.push_back(ch);
                } else if(i + 1 < line.size() && line[i + 1] == '"'){
                    field.push_back(ch); // Две кавычки в CSV означают одну кавычку в поле
                    ++i;
                } else{
                    quoted = false;
                    if(i + 1 < line.size() && line[i + 1] != ','){
                        throw std::runtime_error("лишний символ после закрывающей кавычки");
                    }
                }
            } else if(ch == ','){
                if(++column == row.size()){
                    throw std::runtime_error("слишком много столбцов в записи");
                }
            } else if(ch == '"' && field.empty()){
                quoted = true;
            } else{
                field.push_back(ch);
            }
        }
        if(!quoted){
            if(column + 1 != row.size()){
                throw std::runtime_error("слишком мало столбцов в записи");
            }
            return true;
        }
        row[column] += crlf ? "\r\n" : "\n"; // Сохраняем перенос внутри поля в кавычках
    }
    if(input.bad() || !input.eof()){
        throw std::runtime_error("не удалось прочитать файл");
    }
    if(quoted){
        throw std::runtime_error("поле в кавычках не закрыто");
    }
    return false;
}

bool parseNumber(const std::string& field, double& value){
    const char* start = field.c_str();
    char* end = nullptr;
    value = std::strtod(start, &end);
    return end != start && std::isfinite(value) &&
           trim(std::string_view(end, field.size() - (end - start))).empty();
}

bool readCar(const CsvRow& row, Car& car){
    car.vin.assign(trim(row[Vin]));
    return !car.vin.empty() && !trim(row[Make]).empty() && !trim(row[Model]).empty() && !trim(row[Trim]).empty() &&
           parseNumber(row[Year], car.year) && car.year > 0 && car.year == std::trunc(car.year) &&
           parseNumber(row[Mileage], car.mileage) && car.mileage >= 0 &&
           parseNumber(row[Price], car.price) && car.price > 0;
}

std::string_view rejectReason(const CsvRow& row, Dataset& data, Car& car){
    const auto isNew = trim(row[IsNew]);
    if(isNew == "True"){
        return "машина указана как новая (is_new=True)";
    }
    if(isNew != "False"){
        return "статус подержанной машины не подтверждён (is_new должно быть False)";
    }
    ++data.used;
    if(trim(row[HasAccidents]) != "False" || trim(row[FrameDamaged]) != "False" || trim(row[Salvage]) != "False"){
        return "у машины есть отметки о ДТП, повреждении рамы или статусе salvage либо пропуски в истории";
    }
    ++data.passedHistory;
    if(!readCar(row, car)){
        return "отсутствуют обязательные поля или некорректен год, пробег либо цена";
    }
    return {};
}

} // namespace

std::string_view trim(std::string_view text){
    constexpr std::string_view whitespace = " \t\r\n";
    const auto first = text.find_first_not_of(whitespace);
    if(first == std::string_view::npos){
        return {};
    }
    return text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}

Dataset loadDataset(const char* path, bool buildGroups, std::string_view requestedVin){
    std::ifstream input(path, std::ios::binary);
    if(!input){
        throw std::runtime_error(std::string("Не удалось открыть CSV-файл ") + path + ". Проверьте путь к файлу.");
    }
    Dataset data;
    std::unordered_set<std::string> seen;
    CsvRow row;
    try{
        if(!readCsvRow(input, row) || row != carsHeader){
            throw std::runtime_error("ожидался заголовок CSV, который создаёт prepare.py");
        }
        while(readCsvRow(input, row)){
            ++data.rows;
            Car car;
            const auto reason = rejectReason(row, data, car);
            if(!reason.empty()){
                if(!requestedVin.empty() && trim(row[Vin]) == requestedVin){
                    data.vinRejection = reason;
                }
                continue;
            }
            ++data.passedRequired;
            if(seen.insert(car.vin).second && buildGroups){
                car.index = seen.size() - 1;
                data.groups[{std::string(trim(row[Make])), std::string(trim(row[Model])), std::string(trim(row[Trim]))}]
                    .push_back(std::move(car));
            }
        }
    } catch(const std::runtime_error& error){
        throw std::runtime_error("Ошибка CSV после " + std::to_string(data.rows) + " прочитанных записей. " + error.what() + '.');
    }
    data.unique = seen.size();
    std::unordered_set<std::string>{}.swap(seen);
    for(auto& [key, cars] : data.groups){
        std::sort(cars.begin(), cars.end(), [](const Car& left, const Car& right){
            return left.year < right.year;
        });
    }
    return data;
}
